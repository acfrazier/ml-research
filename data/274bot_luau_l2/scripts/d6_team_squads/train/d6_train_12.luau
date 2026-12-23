--!nonstrict
manifest {
    apiVersion = 2,
    name = "Squad Slayer Room Split",
    version = "1.0.0",
    author = "274bot",
    description = "Assigns each squad role an isolated AreaBox for Hill Giants and draws a live roster HUD.",
    category = "Combat",
    tags = { "team", "combat", "slayer", "hud" },
    settings = {
        budgetTicks = { type = "number", default = 60, min = 10, max = 300, label = "Fight tick budget" },
    },
    capabilities = {},
}

local ROSTER = { "alice", "bob", "carol", "dave" }
local BOXES = {
    { min_x = 3218, min_z = 3215, max_x = 3223, max_z = 3220, level = 0 },
    { min_x = 3224, min_z = 3215, max_x = 3229, max_z = 3220, level = 0 },
    { min_x = 3218, min_z = 3221, max_x = 3223, max_z = 3226, level = 0 },
    { min_x = 3224, min_z = 3221, max_x = 3229, max_z = 3226, level = 0 },
}

return {
    tick = function(api: Api)
        if not api.team.join(ROSTER) then
            api.wait()
            return
        end
        api.wait()

        local st = api.team.state()
        if not st then
            api.stop("no team state")
        end

        local box = BOXES[st.role] or BOXES[1]
        local cx = math.floor((box.min_x + box.max_x) / 2)
        local cz = math.floor((box.min_z + box.max_z) / 2)
        local w = api.walk.near(cx, cz, box.level, 2)
        if w.failed then
            api.stop("could not reach slayer quadrant")
        end

        local res = api.combat.fight({
            target = { npc = "Hill Giant" },
            area = box,
            notTargetingOthers = true,
            pick = "nearest",
            food = true,
            budgetTicks = math.floor(api.settings.num("budgetTicks", 60)),
        })

        local dmg = (res.value and res.value.report) and res.value.report.damageTaken or 0
        api.team.signal("slayer", {
            role = st.role,
            tick = api.status.tick(),
            damageTaken = dmg,
            ok = res.kind == "done",
        }, { scope = "member" })
        api.wait()

        api.log("slayer done", "phase=" .. tostring(api.team.get("phase", "team")), "kind=" .. res.kind)
        api.team.signal("slayer", nil)
        api.wait()
        api.stop("slayer wave complete")
    end,

    onPaint = function(ctx: PaintContext)
        local st = api.team.state()
        ctx.fillStyle = "rgba(16, 16, 24, 0.85)"
        ctx:fillRect(10, 10, 210, 96)
        ctx.fillStyle = "#c5e1a5"
        ctx.font = "11px monospace"
        if not st then
            ctx:fillText("Team: none", 18, 28)
            return
        end
        ctx:fillText("Leader: #" .. tostring(st.leader or 0) .. "  Me: #" .. tostring(st.role), 18, 26)
        for i, m in ipairs(st.members) do
            ctx:fillText(tostring(m.role) .. ". " .. m.name .. " [" .. m.state .. "]", 18, 28 + i * 15)
        end
    end,

    onStop = function(_reason: string)
        api.team.leave()
    end,
}
