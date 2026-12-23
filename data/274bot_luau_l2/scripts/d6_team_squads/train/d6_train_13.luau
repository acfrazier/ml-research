--!nonstrict
manifest {
    apiVersion = 2,
    name = "Round-Robin Boss Loot Turn",
    version = "1.0.0",
    author = "274bot",
    description = "Rotates boss loot pickup across active team members via leader election and team signals.",
    category = "Team",
    tags = { "team", "loot", "rotation", "ground" },
    settings = {
        dropName = { type = "string", default = "Dragon bones", label = "Priority drop" },
    },
    capabilities = {},
}

local SQUAD = { "alice", "bob", "carol", "dave" }

return {
    tick = function(api: Api)
        if not api.team.join(SQUAD) then
            api.wait()
            return
        end
        api.wait()

        local st = api.team.state()
        if not st then
            api.stop("no team state")
        end

        local want = api.settings.str("dropName", "Dragon bones")
        local drops = api.ground({ name = want, radius = 12 })
        if #drops == 0 then
            api.stop("no matching ground drop")
        end

        local drop = drops[1]
        if st.isLeader and st.leader then
            api.team.signal("loot_turn", { owner = st.leader, item = drop.name, count = drop.count }, {
                scope = "team",
                latch = true,
            })
            api.interact.obj(drop.tile.x, drop.tile.z, drop.tile.level, "Take", drop.id)
            api.wait()
            api.team.lead()
            api.wait()
            api.log("claimed drop", drop.name, "and passed lead")
        else
            local turn = api.team.get("loot_turn", "team")
            api.log("holding off for leader loot turn", tostring(turn ~= nil))
            api.wait()
        end

        api.stop("loot round complete")
    end,

    onStop = function(_reason: string)
        api.team.leave()
    end,
}
