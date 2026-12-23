--!nonstrict
manifest {
    apiVersion = 2,
    name = "Four-Corner Flank Formation",
    version = "1.0.0",
    author = "274bot",
    description = "Spreads four squad accounts across role-assigned flanking tiles and reports arrival.",
    category = "Team",
    tags = { "team", "flanking", "formation", "walk" },
    settings = {},
    capabilities = {},
}

local ROSTER = { "alice", "bob", "carol", "dave" }
local FLANKS = {
    { x = 3220, z = 3216, level = 0 },
    { x = 3225, z = 3216, level = 0 },
    { x = 3225, z = 3221, level = 0 },
    { x = 3220, z = 3221, level = 0 },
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

        local flank = FLANKS[st.role] or FLANKS[1]
        local moved = api.walk.to(flank.x, flank.z, flank.level)
        if moved.failed then
            api.stop("flank walk failed")
        end

        local x, z = api.status.tile()
        api.team.signal("flank", {
            x = x or flank.x,
            z = z or flank.z,
            role = st.role,
            ready = true,
        }, { scope = "member" })
        api.wait()

        local phase = api.team.get("phase", "team")
        api.log("role", st.role, "holding flank; team phase=", tostring(phase))
        api.team.signal("flank", nil)
        api.wait()
        api.stop("flank formation verified")
    end,

    onPaint = function(ctx: PaintContext)
        local st = api.team.state()
        ctx.fillStyle = "rgba(12, 20, 30, 0.85)"
        ctx:fillRect(10, 10, 195, 36)
        ctx.fillStyle = "#80deea"
        ctx.font = "12px monospace"
        local roleTxt = st and (tostring(st.role) .. "/" .. tostring(st.size)) or "none"
        ctx:fillText("Flank role: " .. roleTxt, 18, 32)
    end,

    onStop = function(_reason: string)
        api.team.leave()
    end,
}
