--!nonstrict
manifest {
    apiVersion = 2,
    name = "Squad Route Scout and March",
    version = "1.0.0",
    author = "274bot",
    description = "Leader scouts a route, latches route telemetry to the team, marches staggered flanks, and rotates lead.",
    category = "Team",
    tags = { "team", "routing", "march", "hud" },
    settings = {
        allowTeleports = { type = "boolean", default = false, label = "Allow teleports" },
    },
    capabilities = {},
}

local SQUAD = { "alice", "bob", "carol", "dave" }
local OBJECTIVE = { x = 3232, z = 3222, level = 0 }

return {
    tick = function(api: Api)
        if not api.team.join(SQUAD) then
            api.wait()
            return
        end
        api.wait()

        local st = api.team.state()
        local x, z, level = api.status.tile()
        if not st or not x or not z or not level then
            api.stop("missing team or tile")
        end

        local allowTp = api.settings.bool("allowTeleports", false)
        if st.isLeader then
            api.route.inspect({ x = x, z = z, level = level }, OBJECTIVE, { allow_teleports = allowTp })
            api.wait()
            local plan = api.route.result()
            if plan then
                api.team.signal("route_plan", {
                    ok = plan.ok,
                    ticks = plan.ticks,
                    hops = #plan.hops,
                }, { scope = "team", latch = true })
                api.wait()
            end
        end

        local sharedPlan = api.team.get("route_plan", "team")
        api.log("marching role", st.role, "sharedPlan=" .. tostring(sharedPlan ~= nil))

        local w = api.walk.to(OBJECTIVE.x + st.role - 1, OBJECTIVE.z, OBJECTIVE.level, {
            allow_teleports = allowTp,
        })
        if w.failed then
            api.stop("squad march failed")
        end

        if st.isLeader then
            api.team.lead()
            api.wait()
        end
        api.stop("squad reached objective")
    end,

    onPaint = function(ctx: PaintContext)
        local st = api.team.state()
        ctx.fillStyle = "rgba(14, 24, 28, 0.85)"
        ctx:fillRect(10, 10, 225, 48)
        ctx.fillStyle = "#80cbc4"
        ctx.font = "12px monospace"
        local role = st and st.role or 0
        local lead = st and st.leader or 0
        ctx:fillText("Squad March  Role #" .. tostring(role) .. "  Lead #" .. tostring(lead), 18, 28)
        ctx:fillText("Team size: " .. tostring(st and st.size or 0), 18, 46)
    end,

    onStop = function(_reason: string)
        api.team.leave()
    end,
}
